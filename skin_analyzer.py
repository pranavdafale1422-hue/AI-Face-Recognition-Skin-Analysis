import os
import sys
import cv2
import numpy as np
from PIL import Image
import io

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from face_engine import detect_faces

def clamp(val, min_val, max_val):
    return max(min_val, min_val if val < min_val else min(val, max_val))

def analyze_skin(bgr_image):
    """
    Performs comprehensive visual skin feature analysis on the given BGR image.
    Returns:
      (metrics_dict, annotated_bgr_image)
    """
    img_h, img_w = bgr_image.shape[:2]
    annotated = bgr_image.copy()

    # Robust face detection using multi-cascade engine
    faces = detect_faces(bgr_image, min_size=(50, 50))
    face_detected = len(faces) > 0
    face_count = len(faces)

    if face_detected:
        raw_fx, raw_fy, raw_fw, raw_fh = max(faces, key=lambda f: f[2] * f[3])
        fx = max(0, int(raw_fx))
        fy = max(0, int(raw_fy))
        fw = min(img_w - fx, int(raw_fw))
        fh = min(img_h - fy, int(raw_fh))
        face_roi = bgr_image[fy:fy+fh, fx:fx+fw]
    else:
        # Fallback to center frame
        fx, fy, fw, fh = int(img_w * 0.15), int(img_h * 0.15), int(img_w * 0.7), int(img_h * 0.7)
        face_roi = bgr_image[fy:fy+fh, fx:fx+fw]

    # Draw Face Bounding Box
    if face_detected:
        cv2.rectangle(annotated, (fx, fy), (fx + fw, fy + fh), (0, 220, 0), 2)
        cv2.putText(annotated, f"Face Detected ({face_count})", (fx, max(20, fy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    else:
        cv2.rectangle(annotated, (fx, fy), (fx + fw, fy + fh), (120, 160, 220), 1)
        cv2.putText(annotated, "Center Analysis Zone", (fx, max(20, fy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 160, 220), 1)

    # 2. Define Facial ROIs (Forehead, Left Cheek, Right Cheek, Chin)
    # Forehead: Y: 6% to 26%, X: 20% to 80%
    forehead_box = (
        int(fx + fw * 0.20),
        int(fy + fh * 0.06),
        int(fw * 0.60),
        int(fh * 0.20)
    )

    # Left Cheek: Y: 46% to 72%, X: 8% to 38%
    left_cheek_box = (
        int(fx + fw * 0.08),
        int(fy + fh * 0.46),
        int(fw * 0.30),
        int(fh * 0.26)
    )

    # Right Cheek: Y: 46% to 72%, X: 62% to 92%
    right_cheek_box = (
        int(fx + fw * 0.62),
        int(fy + fh * 0.46),
        int(fw * 0.30),
        int(fh * 0.26)
    )

    # Chin: Y: 76% to 94%, X: 32% to 68%
    chin_box = (
        int(fx + fw * 0.32),
        int(fy + fh * 0.76),
        int(fw * 0.36),
        int(fh * 0.18)
    )

    roi_boxes = [forehead_box, left_cheek_box, right_cheek_box, chin_box]

    # Draw ROI Guide Outlines (subtle blue-gray)
    for rx, ry, rw, rh in roi_boxes:
        if rw > 10 and rh > 10:
            cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (200, 160, 60), 1)

    # Helper to safely crop
    def get_crop(box):
        bx, by, bw, bh = box
        bx1 = max(0, bx)
        by1 = max(0, by)
        bx2 = min(img_w, bx + bw)
        by2 = min(img_h, by + bh)
        if bx2 > bx1 and by2 > by1:
            return bgr_image[by1:by2, bx1:bx2], (bx1, by1)
        return None, (0, 0)

    # ==========================================
    # 3. ACNE & BLEMISH DETECTION
    # ==========================================
    # We look for localized red spots on cheeks & chin using CIELAB a* channel and morphological Top-Hat
    acne_spots = []
    for box in [left_cheek_box, right_cheek_box, chin_box]:
        crop, (offset_x, offset_y) = get_crop(box)
        if crop is None or crop.size == 0:
            continue

        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)

        # Morphological Top-Hat filter to isolate spots redder than surrounding skin
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        tophat = cv2.morphologyEx(a_chan, cv2.MORPH_TOPHAT, kernel)

        # Thresholding for elevated redness
        _, thresh = cv2.threshold(tophat, 7, 255, cv2.THRESH_BINARY)
        cnts_res = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = cnts_res[0] if len(cnts_res) == 2 else cnts_res[1]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 8 <= area <= 320:
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                if 2 <= radius <= 16:
                    global_x = int(cx + offset_x)
                    global_y = int(cy + offset_y)
                    acne_spots.append((global_x, global_y, int(radius)))

    # Draw Acne Overlays (Red Circles)
    for ax, ay, ar in acne_spots:
        cv2.circle(annotated, (ax, ay), max(ar, 4), (0, 0, 240), 2)

    acne_count = len(acne_spots)
    if acne_count == 0:
        acne_severity = "None"
    elif acne_count <= 4:
        acne_severity = "Mild"
    elif acne_count <= 11:
        acne_severity = "Moderate"
    else:
        acne_severity = "Severe"

    # ==========================================
    # 4. DARK SPOTS & HYPERPIGMENTATION DETECTION
    # ==========================================
    dark_spots = []
    for box in [left_cheek_box, right_cheek_box, forehead_box]:
        crop, (offset_x, offset_y) = get_crop(box)
        if crop is None or crop.size == 0:
            continue

        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]

        # Black-Hat isolates dark spots against surrounding brighter skin
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        blackhat = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, kernel)

        _, thresh = cv2.threshold(blackhat, 12, 255, cv2.THRESH_BINARY)
        cnts_res = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = cnts_res[0] if len(cnts_res) == 2 else cnts_res[1]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 10 <= area <= 400:
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                # Avoid overlapping exactly with an acne spot
                is_overlap = any(abs(cx + offset_x - ax) < 8 and abs(cy + offset_y - ay) < 8 for ax, ay, _ in acne_spots)
                if not is_overlap and 2 <= radius <= 18:
                    global_x = int(cx + offset_x)
                    global_y = int(cy + offset_y)
                    dark_spots.append((global_x, global_y, int(radius)))

    # Draw Pigmentation Overlays (Amber/Orange Circles)
    for dx, dy, dr in dark_spots:
        cv2.circle(annotated, (dx, dy), max(dr, 4), (0, 160, 255), 2)

    dark_spot_count = len(dark_spots)
    if dark_spot_count == 0:
        pigmentation_severity = "None"
    elif dark_spot_count <= 4:
        pigmentation_severity = "Low"
    elif dark_spot_count <= 10:
        pigmentation_severity = "Moderate"
    else:
        pigmentation_severity = "High"

    # ==========================================
    # 5. WRINKLE & FINE LINE DETECTION
    # ==========================================
    wrinkle_lines = []
    total_wrinkle_pixels = 0
    forehead_area = 1

    # Analyze forehead and lateral eye regions for crease lines
    f_crop, (fx_off, fy_off) = get_crop(forehead_box)
    if f_crop is not None and f_crop.size > 0:
        forehead_area = f_crop.shape[0] * f_crop.shape[1]
        f_gray = cv2.cvtColor(f_crop, cv2.COLOR_BGR2GRAY)
        f_blur = cv2.GaussianBlur(f_gray, (3, 3), 0)
        edges = cv2.Canny(f_blur, 35, 85)

        # Filter horizontal/crease lines
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=14, maxLineGap=6)
        if lines is not None:
            for line in lines:
                pts = np.asarray(line).ravel()
                if len(pts) >= 4:
                    x1, y1, x2, y2 = int(pts[0]), int(pts[1]), int(pts[2]), int(pts[3])
                    # Creases on forehead are predominantly horizontal or slightly angled
                    if abs(x2 - x1) >= abs(y2 - y1):
                        gx1, gy1 = x1 + fx_off, y1 + fy_off
                        gx2, gy2 = x2 + fx_off, y2 + fy_off
                        wrinkle_lines.append(((gx1, gy1), (gx2, gy2)))
                        total_wrinkle_pixels += int(np.hypot(x2 - x1, y2 - y1))

    # Draw Wrinkle Highlights (Cyan Lines)
    for pt1, pt2 in wrinkle_lines:
        cv2.line(annotated, pt1, pt2, (255, 230, 0), 2)

    wrinkle_count = len(wrinkle_lines)
    wrinkle_density = round((total_wrinkle_pixels / max(forehead_area, 100)) * 100, 2)
    if wrinkle_count == 0 or wrinkle_density < 0.8:
        wrinkle_severity = "Minimal / Smooth"
    elif wrinkle_density < 3.2:
        wrinkle_severity = "Fine Lines"
    elif wrinkle_density < 7.0:
        wrinkle_severity = "Moderate"
    else:
        wrinkle_severity = "Prominent"

    # ==========================================
    # 6. REDNESS & ERYTHEMA ANALYSIS
    # ==========================================
    # Compute normalized redness on cheeks: (R - G) / (R + G)
    redness_percentages = []
    for box in [left_cheek_box, right_cheek_box]:
        crop, _ = get_crop(box)
        if crop is not None and crop.size > 0:
            b, g, r = cv2.split(crop.astype(np.float32))
            denom = r + g + 1e-5
            red_ratio = (r - g) / denom
            elevated_red = (red_ratio > 0.18) & (r > 70)
            redness_percentages.append(float(elevated_red.mean() * 100))

    redness_percent = round(float(np.mean(redness_percentages)) if redness_percentages else 0.0, 1)
    if redness_percent < 6.0:
        redness_severity = "Normal"
    elif redness_percent < 16.0:
        redness_severity = "Mild Flush"
    elif redness_percent < 30.0:
        redness_severity = "Elevated Redness"
    else:
        redness_severity = "High Erythema"

    # ==========================================
    # 7. TEXTURE & PORE ROUGHNESS
    # ==========================================
    texture_scores = []
    for box in [left_cheek_box, right_cheek_box]:
        crop, _ = get_crop(box)
        if crop is not None and crop.size > 0:
            c_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(c_gray, cv2.CV_64F).var()
            texture_scores.append(lap_var)

    raw_texture = float(np.mean(texture_scores)) if texture_scores else 15.0
    # Normalize roughly to a 0-100 texture roughness score
    texture_score = round(clamp(raw_texture / 12.0 * 10.0, 10.0, 95.0), 1)

    if texture_score < 35:
        texture_quality = "Smooth & Refined"
    elif texture_score < 60:
        texture_quality = "Balanced"
    else:
        texture_quality = "Textured / Visible Pores"

    # ==========================================
    # 8. COMPOSITE SKIN HEALTH SCORE (0-100)
    # ==========================================
    # Deductions
    acne_penalty = min(28.0, acne_count * 2.8)
    dark_penalty = min(22.0, dark_spot_count * 2.2)
    wrinkle_penalty = min(22.0, wrinkle_density * 2.5)
    redness_penalty = min(18.0, max(0.0, redness_percent - 5.0) * 0.7)
    texture_penalty = min(10.0, max(0.0, texture_score - 55.0) * 0.25)

    total_deductions = acne_penalty + dark_penalty + wrinkle_penalty + redness_penalty + texture_penalty
    overall_score = int(round(clamp(100.0 - total_deductions, 25.0, 98.0)))

    # Determine Primary Concern
    concerns = [
        ("Acne & Blemishes", acne_penalty),
        ("Hyperpigmentation & Dark Spots", dark_penalty),
        ("Fine Lines & Wrinkles", wrinkle_penalty),
        ("Redness & Sensitivity", redness_penalty),
        ("Uneven Texture & Pores", texture_penalty),
    ]
    concerns.sort(key=lambda c: c[1], reverse=True)
    top_concern, top_penalty = concerns[0]
    if top_penalty < 6.0 and overall_score >= 82:
        primary_concern = "Healthy & Balanced Skin"
    else:
        primary_concern = top_concern

    # ==========================================
    # 9. COSMETIC SKINCARE RECOMMENDATIONS
    # ==========================================
    recommendations = generate_recommendations(primary_concern, overall_score, acne_count, dark_spot_count, wrinkle_density, redness_percent, texture_score)

    # 10. Add Sleek HUD Header Overlay to Annotated Image (keeps dimensions aligned with original)
    hud_h = min(44, max(32, int(img_h * 0.08)))
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (img_w, hud_h), (28, 24, 22), -1)
    cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)
    cv2.line(annotated, (0, hud_h), (img_w, hud_h), (80, 85, 95), 1)

    hud_text = f"Skin Score: {overall_score}/100 | Concern: {primary_concern} | Acne: {acne_count} | Spots: {dark_spot_count} | Lines: {wrinkle_count}"
    font_scale = min(0.55, max(0.36, img_w / 1100.0))
    cv2.putText(annotated, hud_text, (12, int(hud_h * 0.65)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (245, 245, 245), 1, cv2.LINE_AA)

    metrics = {
        "face_detected": face_detected,
        "face_count": face_count,
        "overall_score": overall_score,
        "primary_concern": primary_concern,
        "acne_count": acne_count,
        "acne_severity": acne_severity,
        "dark_spot_count": dark_spot_count,
        "pigmentation_severity": pigmentation_severity,
        "wrinkle_count": wrinkle_count,
        "wrinkle_density": wrinkle_density,
        "wrinkle_severity": wrinkle_severity,
        "redness_percent": redness_percent,
        "redness_severity": redness_severity,
        "texture_score": texture_score,
        "texture_quality": texture_quality,
        "recommendations": recommendations
    }

    return metrics, annotated


def generate_recommendations(concern, score, acne_count=0, dark_spot_count=0, wrinkle_density=0.0, redness_percent=0.0, texture_score=0.0):
    """
    Comprehensive AI Smart Diagnostic Solutions Engine:
    Evaluates skin health score tier (Optimal, Balanced, Moderate, Critical Care)
    and primary detected condition to formulate tailored cosmetic solutions:
    - If Report is VERY GOOD (Score >= 80): Preventative Anti-Aging & Barrier Defense Protocol
    - If Report is GOOD / BALANCED (Score 70-79): Targeted Balancing & Micro-Correction Protocol
    - If Report is MODERATE (Score 55-69): Active Correction & Epidermal Turnover Protocol
    - If Report is BAD / SEVERE (Score < 55): Emergency Barrier Reconstruction & Anti-Inflammatory Protocol
    """
    # 1. Determine Score Tier and Diagnostic Classification
    if score >= 82:
        tier = "optimal"
        grade = "Grade A — Optimal & Radiant"
        badge_class = "badge-success"
        strategy_title = "AI Preventative Longevity & Environmental Defense Protocol"
        diagnosis_summary = (
            f"Skin Health Score: {score}/100. Outstanding barrier integrity with balanced sebum and hydration. "
            "Your AI solution focuses on cellular longevity, free radical neutralization, and photo-aging prevention."
        )
    elif score >= 70:
        tier = "good"
        grade = "Grade B — Balanced / Mild Imbalance"
        badge_class = "badge-info"
        strategy_title = "AI Balanced Focus & Micro-Correction Regimen"
        diagnosis_summary = (
            f"Skin Health Score: {score}/100. Good foundational barrier with localized minor imbalances ({concern}). "
            "Your AI solution applies targeted micro-actives to arrest early blemishes before dermal escalation."
        )
    elif score >= 55:
        tier = "moderate"
        grade = "Grade C — Active Imbalance / Requires Focused Care"
        badge_class = "badge-warning"
        strategy_title = "AI Active Correction & Epidermal Turnover Protocol"
        diagnosis_summary = (
            f"Skin Health Score: {score}/100. Moderate symptom load detected in {concern}. "
            "Your AI protocol targets chemical decongestion, melanin stabilization, and boosting collagen synthesis."
        )
    else:
        tier = "severe"
        grade = "Grade D/E — Compromised Barrier / Intensive Care Required"
        badge_class = "badge-danger"
        strategy_title = "AI Emergency Barrier Reconstruction & Anti-Inflammatory Protocol"
        diagnosis_summary = (
            f"Skin Health Score: {score}/100. Significant barrier distress detected with active inflammation and high symptom density. "
            "All harsh exfoliants must be paused immediately to focus exclusively on soothing, lipid replenishment, and calming erythema."
        )

    # 2. Condition-Specific Routine Formulations
    recs = {
        "score": score,
        "grade": grade,
        "tier": tier,
        "badge_class": badge_class,
        "strategy_title": strategy_title,
        "diagnosis_summary": diagnosis_summary,
        "primary_concern": concern,
        "morning": [],
        "evening": [],
        "weekly_treatment": [],
        "key_ingredients": [],
        "ingredients_to_avoid": [],
        "dos": [],
        "donts": [],
        "recovery_timeline": [],
        "lifestyle_diet": [],
        "clinical_guidance": ""
    }

    # =========================================================================
    # A. VERY GOOD / OPTIMAL REPORT (Score >= 82)
    # =========================================================================
    if tier == "optimal":
        recs["morning"] = [
            "Step 1 (Cleanse): Gentle sulfate-free antioxidant gel or amino-acid cleanser with lukewarm water.",
            "Step 2 (Antioxidant Shield): Vitamin C (12–15% L-Ascorbic Acid) serum to neutralize UV free radicals and environmental ozone.",
            "Step 3 (Hydration): Multi-molecular Hyaluronic Acid + Ceramide lightweight water-gel moisturizer.",
            "Step 4 (Photo-Defense): Broad-Spectrum Mineral/Hybrid SPF 50+ PA++++ (critical to protect your high health score)."
        ]
        recs["evening"] = [
            "Step 1 (Double Cleanse): Nourishing cleansing balm to lift sunscreen and micro-particulates, followed by a mild low-pH wash.",
            "Step 2 (Cellular Renewal): Multi-peptide firming serum (Copper Tripeptide-1 + Matrixyl 3000) for collagen scaffolding.",
            "Step 3 (Barrier Seal): Ceramide NP/AP lipid night fluid with 3% Niacinamide and squalane to lock in hydration."
        ]
        recs["weekly_treatment"] = [
            "1x per week: Mild Polyhydroxy Acid (PHA 5%) or fruit enzyme exfoliant to sweep away dull cells without disrupting natural microflora.",
            "1x per week: Intensive biocellulose or Centella Asiatica hydration sheet mask."
        ]
        recs["key_ingredients"] = [
            "Vitamin C (L-Ascorbic Acid)",
            "Ceramides (NP, AP, EOP)",
            "Copper Tripeptides",
            "Hyaluronic Acid (Multi-Molecular)",
            "Broad-Spectrum SPF 50+ PA++++"
        ]
        recs["ingredients_to_avoid"] = [
            "Aggressive high-concentration chemical peels (unnecessary when skin is balanced; risks barrier disruption)",
            "Rough physical walnut or apricot scrubs",
            "Denatured alcohol (Alcohol Denat) which causes transepidermal water evaporation",
            "Heavy synthetic fragrances"
        ]
        recs["dos"] = [
            "Reapply SPF 50 every 2–3 hours when spending extended time in outdoor daylight.",
            "Drink 2.5–3 liters of water daily to maintain cellular turgor and dermal fullness.",
            "Keep routine minimalist and consistent: consistent hydration beats rotating 10+ different products.",
            "Sleep on a clean mulberry silk or satin pillowcase to reduce friction wrinkles and bacterial transfer."
        ]
        recs["donts"] = [
            "Do not introduce multiple new active serums simultaneously.",
            "Do not skip daily sunscreen on cloudy or overcast days (up to 80% of UVA penetrates clouds).",
            "Do not wash face with hot water—warm water protects your natural acid mantle.",
            "Do not sleep with makeup or sunscreen residue on your skin."
        ]
        recs["recovery_timeline"] = [
            {"phase": "Weeks 1–2", "title": "Hydration Lock", "action": "Deep moisture barrier stabilization; skin surface achieves natural glow."},
            {"phase": "Weeks 3–6", "title": "Antioxidant Fortification", "action": "Resilience against urban pollution and environmental oxidative stress."},
            {"phase": "Month 2+", "title": "Cellular Longevity", "action": "Long-term collagen preservation and sustained skin health score above 85/100."}
        ]
        recs["lifestyle_diet"] = [
            "Nutrition: Antioxidant-rich Mediterranean diet with blueberries, leafy greens, walnuts, and wild salmon (Omega-3s).",
            "Sleep: Prioritize 7.5–8 hours of restorative sleep to maximize peak human growth hormone (HGH) cellular repair between 10 PM and 2 AM.",
            "Stress: Practice 10 minutes of daily mindfulness to keep cortisol baseline low, preserving elastin fibers."
        ]
        recs["clinical_guidance"] = "Your skin is in optimal condition! No clinical or prescription intervention required. Continue periodic tracking every 2 weeks."

    # =========================================================================
    # B. BAD / SEVERE REPORT (Score < 55) — EMERGENCY RECOVERY PROTOCOL
    # =========================================================================
    elif tier == "severe":
        recs["morning"] = [
            "Step 1 (Ultra-Gentle Wash): Non-foaming, physiological pH 5.5 milky cleanser; rinse with lukewarm water (never hot).",
            "Step 2 (Calming Serum): Centella Asiatica (Cica 10%) + Panthenol (Pro-Vitamin B5 5%) soothing recovery serum to quell inflammation.",
            "Step 3 (Lipid Repair Cream): Medical-grade Ceramide complex (NP, AP, EOP) with colloidal oat extract to seal compromised lipid bilayer.",
            "Step 4 (Mineral Sunscreen): 100% Zinc Oxide mineral fluid SPF 50 (Zinc is naturally anti-inflammatory and non-stinging)."
        ]
        recs["evening"] = [
            "Step 1 (Cleanse): Single cleanse using gentle oat milk wash. Do not use washcloths or rubbing sponges.",
            "Step 2 (Targeted Active): Azelaic Acid 10% (calms both acne papules and redness without stripping) OR 1.5% encapsulated Salicylic Acid spot treatment only on active comedones.",
            "Step 3 (Overnight Barrier Balm): Restorative barrier balm containing Madecassoside, Bisabolol, and pure plant squalane to prevent transepidermal water loss."
        ]
        recs["weekly_treatment"] = [
            "ZERO physical scrubs, ZERO high-strength acid peels (AHA 30%), and ZERO pore suction devices until score recovers above 65.",
            "2x per week: 10-minute pure colloidal oatmeal or cold green tea soothing facial compress."
        ]
        recs["key_ingredients"] = [
            "Centella Asiatica / Madecassoside",
            "Ceramides (NP, AP, EOP)",
            "Panthenol (Vitamin B5)",
            "Azelaic Acid 10%",
            "Colloidal Oatmeal",
            "Zinc Oxide (Physical SPF)"
        ]
        recs["ingredients_to_avoid"] = [
            "Physical scrubs with rough crushed shells or beads (induce micro-tears and spread bacteria)",
            "High-percentage AHA acids (Glycolic Acid > 7%) while barrier is inflamed",
            "Synthetic perfumes, essential oils (e.g. citrus, lavender, eucalyptus), and drying Alcohol Denat",
            "Layering multiple strong actives in one night (e.g. NEVER combine Retinol + BHA + Vitamin C together)"
        ]
        recs["dos"] = [
            "Strip down strictly to a minimalist 3-step routine (Cleanse, Soothe/Moisturize, Mineral SPF) for 14 days.",
            "Wash pillowcases every 3 days in hypoallergenic, fragrance-free detergent.",
            "Pat face dry gently with a clean disposable tissue instead of a damp towel.",
            "Keep room temperature cool; hot showers and steam rooms worsen dermal erythema."
        ]
        recs["donts"] = [
            "NEVER pick, squeeze, or pop acne lesions (causes dermal rupture, deep scarring, and bacterial seeding).",
            "Do NOT wash face with hot water—it dissolves essential intercellular ceramides.",
            "Do NOT use harsh alcohol astringents or DIY concoctions (lemon juice, toothpaste, baking soda).",
            "Do NOT skip sunscreen—UV radiation permanently darkens post-inflammatory erythema into persistent brown spots."
        ]
        recs["recovery_timeline"] = [
            {"phase": "Days 1–10", "title": "Inflammation Reset", "action": "Halt all active irritants. Stinging subsides, epidermal redness decreases by ~30%."},
            {"phase": "Weeks 2–4", "title": "Targeted Clearance", "action": "Introduce gentle Azelaic Acid. Active papules flatten and barrier lipid density begins restoring."},
            {"phase": "Weeks 5–8", "title": "Structural Stabilization", "action": "Post-inflammatory erythema fades, skin score climbs back toward balanced baseline (65+)."}
        ]
        recs["lifestyle_diet"] = [
            "Nutrition: Eliminate high-glycemic sugars, whey protein powders, and processed dairy that trigger IGF-1 hormone spikes and sebum flares.",
            "Hydration: Drink 3 liters of electrolyte-balanced water daily to assist cellular toxin clearance.",
            "Stress: Cortisol directly stimulates sebaceous gland hyperactivity. Prioritize 8 hours sleep and reduce caffeine intake."
        ]
        recs["clinical_guidance"] = (
            "Dermatologist Advisory: If your lesions are painful, deep cystic nodules under the skin, or if intense redness burns persistently for over 3 weeks, "
            "schedule a consultation with a board-certified dermatologist for prescription clinical treatments (such as topical clindamycin, oral doxycycline, or prescription tretinoin)."
        )

    # =========================================================================
    # C. MODERATE & BALANCED REPORTS (Score 55 - 81) — CONDITION-TARGETED PROTOCOLS
    # =========================================================================
    elif "Acne" in concern:
        recs["morning"] = [
            "Step 1 (Cleanse): Gentle foaming gel cleanser with 1.5–2% Salicylic Acid (BHA) to unclog follicular pores.",
            "Step 2 (Sebum Control): Niacinamide 5% + Zinc PCA 1% clarifying serum to regulate sebum secretion.",
            "Step 3 (Hydration): Oil-free, non-comedogenic water-gel moisturizer with Hyaluronic Acid.",
            "Step 4 (Sun Defense): Broad-spectrum SPF 50+ matte fluid sunscreen (prevents UV from oxidizing sebum into blackheads)."
        ]
        recs["evening"] = [
            "Step 1 (Cleanse): Low-pH gentle cleanser to remove daily buildup without stripping.",
            "Step 2 (Active Treatment): Targeted spot treatment (Benzoyl Peroxide 2.5% or Azelaic Acid 10%) on active blemishes.",
            "Step 3 (Barrier Support): Lightweight ceramide lotion to prevent rebound oiliness caused by dehydration."
        ]
        recs["weekly_treatment"] = [
            "1x per week: Kaolin/Bentonite clay mask on T-zone to absorb excess micro-sebum without over-drying.",
            "Hydrocolloid pimple patches overnight over open blemishes to accelerate healing."
        ]
        recs["key_ingredients"] = ["Salicylic Acid (BHA 2%)", "Niacinamide (5%)", "Zinc PCA", "Azelaic Acid (10%)", "Ceramides"]
        recs["ingredients_to_avoid"] = ["Heavy comedogenic oils (coconut oil, cocoa butter)", "Drying alcohol toners", "Physical gritty facial scrubs"]
        recs["dos"] = ["Wash face twice daily and immediately after sweating.", "Keep hair products away from forehead to prevent pomade acne."]
        recs["donts"] = ["Do not pick or squeeze blemishes.", "Do not apply heavy occlusive creams over active pimples."]
        recs["recovery_timeline"] = [
            {"phase": "Weeks 1–2", "title": "Pore Decongestion", "action": "Salicylic acid dissolves trapped sebum; early micro-comedones begin clearing."},
            {"phase": "Weeks 3–5", "title": "Lesion Resolution", "action": "Active inflammation subsides, new breakouts drop by over 50%."},
            {"phase": "Weeks 6+", "title": "Blemish Maintenance", "action": "Clear pore canals maintained; post-acne redness transitions into smooth skin."}
        ]
        recs["lifestyle_diet"] = ["Cut refined sugar and dairy; increase dietary zinc (pumpkin seeds, lentils) and green tea polyphenols."]
        recs["clinical_guidance"] = "For recurring cystic or hormonal breakouts unresponsive to BHA after 6 weeks, consult a dermatologist for topical retinoid prescriptions."

    elif "Pigmentation" in concern or "Dark Spots" in concern:
        recs["morning"] = [
            "Step 1 (Cleanse): Mild antioxidant cream cleanser.",
            "Step 2 (Brightening Active): Vitamin C (10–15% L-Ascorbic Acid or 3-O-Ethyl Ascorbic Acid) to inhibit tyrosinase melanin synthesis.",
            "Step 3 (Hydration): Hyaluronic Acid daily moisturizer.",
            "Step 4 (Strict UV Shield): High-protection SPF 50+ PA++++ (critical—UV immediately triggers melanocytes to darken spots)."
        ]
        recs["evening"] = [
            "Step 1 (Cleanse): Gentle foaming face wash to lift daily grime.",
            "Step 2 (Pigment Corrector): Alpha Arbutin 2% + Tranexamic Acid 3% serum to fade localized hyperpigmentation clusters.",
            "Step 3 (Cell Turnover): Niacinamide 4% barrier cream to block melanin transfer to keratinocytes."
        ]
        recs["weekly_treatment"] = ["1–2x per week: Gentle Lactic Acid (5–10%) chemical exfoliation to slough off pigmented surface cells."]
        recs["key_ingredients"] = ["Alpha Arbutin", "Tranexamic Acid", "Vitamin C", "Niacinamide", "Broad-Spectrum SPF 50+"]
        recs["ingredients_to_avoid"] = ["Harsh scrubs (friction causes friction-induced hyperpigmentation)", "Sunbathing / tanning beds without SPF"]
        recs["dos"] = ["Apply sunscreen generously every single morning 15 minutes before stepping outside.", "Wear UV-blocking hats in direct sunlight."]
        recs["donts"] = ["Do not pick at scabs or acne marks (friction triggers Post-Inflammatory Hyperpigmentation)."]
        recs["recovery_timeline"] = [
            {"phase": "Weeks 1–3", "title": "Melanin Inhibition", "action": "Halts active pigment stimulation; dark spots cease darkening."},
            {"phase": "Weeks 4–7", "title": "Epidermal Exfoliation", "action": "Top layer of melanin-loaded cells sheds; spot contrast softens significantly."},
            {"phase": "Weeks 8+", "title": "Even Complexion", "action": "Complexion uniformity restored; overall skin luminosity noticeably boosted."}
        ]
        recs["lifestyle_diet"] = ["Incorporate citrus fruits, tomatoes (lycopene), and polyphenol-rich green tea to boost internal photoprotection."]
        recs["clinical_guidance"] = "For deep dermal melasma or recalcitrant sun spots, consult a dermatologist for prescription hydroquinone or Q-switched laser therapies."

    elif "Wrinkle" in concern or "Lines" in concern:
        recs["morning"] = [
            "Step 1 (Cleanse): Hydrating milk or lotion cleanser that preserves natural moisture barrier.",
            "Step 2 (Plumping Hydration): Multi-molecular Hyaluronic Acid + Copper Peptide serum to immediately plump fine crease lines.",
            "Step 3 (Collagen Support): Firming Ceramide + Peptide daily moisture cream.",
            "Step 4 (Photo-Defense): Antioxidant-enriched SPF 50+ sunscreen (photoaging causes 80% of premature facial lines)."
        ]
        recs["evening"] = [
            "Step 1 (Cleanse): Gentle cream cleanser with lukewarm water.",
            "Step 2 (Active Retinoid): Encapsulated Retinol (0.2%–0.5%) or Retinaldehyde to trigger deep dermal collagen synthesis (start 2x/week, build up gradually).",
            "Step 3 (Barrier Recovery): Rich Peptide + Squalane recovery night cream to prevent retinoid dryness."
        ]
        recs["weekly_treatment"] = ["1x per week: Overnight hydration sleep mask with Ceramides and Adenosine to intensely hydrate expression lines."]
        recs["key_ingredients"] = ["Encapsulated Retinol", "Copper Peptides", "Multi-Weight Hyaluronic Acid", "Ceramides", "Adenosine"]
        recs["ingredients_to_avoid"] = ["Harsh alcohol-based astringents that dehydrate skin and accentuate fine lines", "Using Retinol on damp skin"]
        recs["dos"] = ["Introduce retinoids slowly (sandwich method: moisturizer -> retinol -> moisturizer).", "Stay hydrated throughout the day."]
        recs["donts"] = ["Do NOT combine Retinol with strong exfoliating acids (AHA/BHA) in the same routine.", "Do not squint—use UV sunglasses."]
        recs["recovery_timeline"] = [
            {"phase": "Weeks 1–3", "title": "Dermal Plumping", "action": "Hyaluronic acid rehydrates stratum corneum; superficial fine lines soften."},
            {"phase": "Weeks 4–8", "title": "Cellular Retinization", "action": "Retinoid accelerates cell turnover; skin texture refines and elasticity improves."},
            {"phase": "Month 3+", "title": "Collagen Remodeling", "action": "Increased dermal thickness and long-term reduction in wrinkle surface density."}
        ]
        recs["lifestyle_diet"] = ["Bone broth, collagen peptides, vitamin C (essential for collagen cross-linking), and minimizing sleep on side/stomach."]
        recs["clinical_guidance"] = "For static deep wrinkles and structural folds, discuss preventative treatments (such as prescription Tretinoin or targeted neuromodulators) with a dermatologist."

    elif "Redness" in concern:
        recs["morning"] = [
            "Step 1 (Cleanse): Ultra-gentle sulfate-free milky cleanser with cool/lukewarm water.",
            "Step 2 (Vascular Calming): Centella Asiatica (Cica) + 10% Azelaic Acid calming serum to reduce superficial capillary dilation.",
            "Step 3 (Barrier Lotion): Soothing Panthenol / Ceramide barrier lotion with Bisabolol.",
            "Step 4 (Mineral SPF): Gentle 100% Zinc Oxide mineral sunscreen SPF 50 (chemical sunscreens can warm and flush sensitive skin)."
        ]
        recs["evening"] = [
            "Step 1 (Cleanse): Lukewarm water rinse with soothing non-foaming wash.",
            "Step 2 (Calming Essence): Mugwort, Cica, or Heartleaf soothing fluid essence.",
            "Step 3 (Barrier Balm): Rich barrier repair recovery cream with colloidal oat and squalane."
        ]
        recs["weekly_treatment"] = ["2x per week: Chilled Centella Asiatica sheet mask or cool compress to rapidly constrict flushed capillaries."]
        recs["key_ingredients"] = ["Centella Asiatica (Cica)", "Azelaic Acid (10%)", "Panthenol (B5)", "Colloidal Oatmeal", "Zinc Oxide"]
        recs["ingredients_to_avoid"] = ["Hot water, steam rooms, saunas", "Synthetic fragrance, menthol, camphor, peppermint", "Alcohol Denat and abrasive facial brushes"]
        recs["dos"] = ["Pat dry gently—never rub skin with towels.", "Use physical mineral sunscreen with Zinc Oxide to calm flush triggers."]
        recs["donts"] = ["Do not eat excessively spicy food or hot beverages right before bedtime.", "Do not use physical scrub exfoliators."]
        recs["recovery_timeline"] = [
            {"phase": "Days 1–7", "title": "Thermal Calming", "action": "Capillary flushing decreases; burning/stinging sensations resolve."},
            {"phase": "Weeks 2–4", "title": "Capillary Resilience", "action": "Azelaic acid reduces cheek erythema percentage significantly."},
            {"phase": "Weeks 5+", "title": "Barrier Equilibrium", "action": "Lipid shield prevents external allergen penetration; skin tone balances."}
        ]
        recs["lifestyle_diet"] = ["Avoid vasodilator triggers: hot spicy foods, excessive alcohol, and extreme temperature fluctuations."]
        recs["clinical_guidance"] = "If facial redness involves persistent broken telangiectasias (spider veins) or ocular discomfort, consult a dermatologist for Rosacea management or vascular IPL laser."

    else:
        # Texture & Pores
        recs["morning"] = [
            "Step 1 (Cleanse): Balancing gentle gel cleanser.",
            "Step 2 (Pore Refiner): Niacinamide 10% + Zinc 1% pore-refining serum to tighten follicular walls.",
            "Step 3 (Hydration): Mattifying oil-balancing gel lotion with green tea extract.",
            "Step 4 (Pore Defense): Pore-blurring matte finish mineral SPF 50 sunscreen."
        ]
        recs["evening"] = [
            "Step 1 (Cleanse): Low-pH cleanser to remove sebum oxidation.",
            "Step 2 (Micro-Exfoliation): Mild PHA (Gluconolactone) / LHA exfoliating toner (gentle chemical clearing of pore margins).",
            "Step 3 (Hydration): Lightweight barrier moisturizer with Hyaluronic Acid."
        ]
        recs["weekly_treatment"] = ["1–2x per week: Gentle enzymatic exfoliating mask followed by cold water rinse to smooth uneven spatial roughness."]
        recs["key_ingredients"] = ["Niacinamide (10%)", "Polyhydroxy Acids (PHA)", "Zinc PCA", "Green Tea Extract", "Hyaluronic Acid"]
        recs["ingredients_to_avoid"] = ["Pore-clogging heavy waxes", "Strong 70% alcohol astringents (causes rebound oil overproduction)", "Aggressive blackhead suction devices"]
        recs["dos"] = ["Double cleanse thoroughly at night if wearing long-wear makeup or waterproof sunscreen.", "Keep hydration high to normalize pore elasticity."]
        recs["donts"] = ["Do not pick or squeeze pores with nails (permanently dilates pore margins).", "Do not over-exfoliate."]
        recs["recovery_timeline"] = [
            {"phase": "Weeks 1–2", "title": "Surface Smoothing", "action": "Gentle PHA clears dead keratinized plugs; rough texture index drops."},
            {"phase": "Weeks 3–5", "title": "Pore Refinement", "action": "Niacinamide boosts follicular elasticity; visible pore diameters reduce."},
            {"phase": "Weeks 6+", "title": "Refined Canvas", "action": "Balanced oil-to-water ratio; smooth, refined skin texture achieved."}
        ]
        recs["lifestyle_diet"] = ["Increase dietary fiber and green tea polyphenols; maintain regular cardiovascular exercise to promote micro-circulation."]
        recs["clinical_guidance"] = "For deep icepick scarring or severely enlarged pores, consult a dermatologist for medical microneedling or fractional non-ablative laser."

    # Backward compatibility with existing keys
    recs["advice"] = recs["diagnosis_summary"]

    return recs
