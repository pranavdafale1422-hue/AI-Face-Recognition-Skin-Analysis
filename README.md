# AI-Based Face Recognition and Skin Analysis System

A comprehensive, end-to-end web application that combines **Computer Vision**, **Biometric Face Recognition**, **Multi-Condition Skin Feature Analysis**, and **Automated Clinical Reporting**.

This system is built in direct compliance with the project synopsis **`face recognise skin analysis project 1.pdf`** (Aishwarya Mahesh Kale, Roll No. 54).

---

## 🌟 Key Features

1. **Biometric Face Recognition & 1-Click Face Login**:
   - Built on OpenCV's **Local Binary Patterns Histograms (LBPH)** recognizer (`cv2.face.LBPHFaceRecognizer`).
   - Zero heavy neural networks; enrolls user face crops in milliseconds.
   - Provides a **"Face Biometric Login"** option using the laptop's live webcam.

2. **Laptop Built-in Camera & File Upload**:
   - Live browser camera viewfinder using **HTML5 WebRTC** (`navigator.mediaDevices.getUserMedia`).
   - Instant "Capture & Analyze" button alongside standard image upload (PNG, JPG, WEBP).

3. **Multi-Condition Computer Vision Skin Analysis**:
   - **Facial ROI Segmentation**: Isolates Forehead, Cheeks, and Chin while masking out non-skin elements.
   - **Acne & Blemish Detection**: Morphological Top-Hat filtering in CIELAB $a^*$ space to isolate and count active papules.
   - **Dark Spots / Hyperpigmentation**: Adaptive luminance differential in the $L^*$ channel to measure localized melanin clusters.
   - **Wrinkles & Fine Lines**: Directional Canny edge filtering and Hough line ridge detection on forehead and crow's feet.
   - **Redness / Erythema**: Normalized chromatic ratio $\frac{R - G}{R + G}$ across cheeks.
   - **Texture & Pores**: High-frequency spatial Laplacian variance measuring surface roughness.
   - **Overall Skin Score (0–100)**: Composite skin health grade and primary concern classification.

4. **Visual Diagnostic Overlays**:
   - Generates an annotated diagnostic map with color-coded bounding markers:
     - 🟩 **Green Box**: Detected face bounding box
     - 🟥 **Red Circles**: Detected acne lesions and red blemishes
     - 🟧 **Amber Circles**: Detected hyperpigmentation spots
     - 🟦 **Cyan Lines**: Detected wrinkle creases and fine lines
     - 🏷️ **HUD Header**: Live metrics bar across top of image

5. **Beauty-Tech Skincare Recommendations**:
   - Curated morning (AM) and evening (PM) cosmetic product suggestions (cleanser, active serum, moisturizer, SPF 50) with non-medical disclaimers.

6. **Before & After Progress Engine**:
   - Interactive side-by-side comparison of any two historical scans with quantitative delta calculations (e.g. *"Acne spots reduced by 40%"*).

7. **All 8 Synopsis Reports Suite**:
   1. **Skin Analysis Report**: Single scan visual breakdown.
   2. **Date-Wise Report**: Date-range filtered history.
   3. **User-Wise Report**: Summary statistics and metric averages.
   4. **Skin Concern Report**: Breakdown by concern (Acne, Dark spots, Wrinkles, Redness).
   5. **Skin Score Report**: Progression timeline and rating cards.
   6. **Monthly Report**: Monthly aggregate summary.
   7. **Before & After Report**: Direct comparative progress report.
   8. **Complete Analysis Report (PDF)**: High-resolution downloadable PDF generated via ReportLab.

8. **Admin Portal & Monitoring**:
   - Role-based access control.
   - User account management, biometric enrollment registry, and global analysis audit logs.

9. **Database**:
   - SQLite out-of-the-box (zero configuration required).
   - MySQL turnkey DDL script included in [`schema.sql`](file:///E:/Pythone%20Project/face_skin_analysis_project/schema.sql) for project submission.

---

## 🚀 Quick Start (Running Locally)

### 1. Requirements
- Python 3.10+ (Tested and verified on **Python 3.13**)
- Modern web browser (Chrome, Edge, Firefox)
- Built-in laptop camera or USB webcam

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the Server
```bash
python app.py
```
Open **`http://127.0.0.1:5000`** in your browser.

---

## 🔑 Default Accounts

| Role | Username | Password | Notes |
| :--- | :--- | :--- | :--- |
| **Demo User** | `demo` | `demo1234` | Regular user workspace |
| **Admin** | `admin` | `admin1234` | Full access to `/admin` portal |

*You can also create a new account anytime via the **"Create Account"** page.*

---

## 🧪 Running the Automated Test Suite

To verify the database, computer vision algorithms, face recognition, PDF generation, and all web routes:

```bash
python test_app.py
```

Expected output:
```
============================================================
ALL TESTS PASSED SUCCESSFULLY! (6/6)
============================================================
```

---

## 📁 Project Structure

```
face_skin_analysis_project/
├── app.py                   # Main Flask application & routes
├── skin_analyzer.py         # Multi-condition CV engine & visual overlays
├── face_engine.py           # LBPH Biometric face enrollment & recognition
├── pdf_generator.py         # ReportLab professional PDF report builder
├── test_app.py              # Automated 6-step test suite
├── schema.sql               # MySQL production schema for submission
├── requirements.txt         # Project dependencies
├── cascades/
│   └── haarcascade_frontalface_default.xml # Bundled OpenCV face cascade
├── static/
│   ├── style.css            # Responsive CSS stylesheet
│   ├── uploads/            # Original and annotated scan images
│   └── faces/              # Biometric face enrollment crops
└── templates/
    ├── base.html            # Base layout with navbar
    ├── index.html           # Landing page
    ├── login.html           # Password & Live Face Biometric Login
    ├── register.html        # User registration
    ├── dashboard.html       # User workspace & live camera scanner
    ├── result.html          # Diagnostic result view & recommendations
    ├── compare.html         # Before & After comparison engine
    ├── reports.html         # 8-in-1 Synopsis Reports Suite
    ├── history.html         # User timeline history
    └── admin.html           # Admin portal & user management
```
