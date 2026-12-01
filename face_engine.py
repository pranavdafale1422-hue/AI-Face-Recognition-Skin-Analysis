import os
import sys
import cv2
import numpy as np
from PIL import Image
import io

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

CASCADES_DIR = os.path.join(APP_DIR, "cascades")

_cascades = {}
_yunet_detector = None


def get_cascade(name="haarcascade_frontalface_alt2"):
    """Loads and caches Haar cascade classifiers from local cascades directory or cv2.data."""
    if name not in _cascades:
        filename = f"{name}.xml" if not name.endswith(".xml") else name
        cascade_path = os.path.join(CASCADES_DIR, filename)
        if not os.path.exists(cascade_path) and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            cand = os.path.join(cv2.data.haarcascades, filename)
            if os.path.exists(cand):
                cascade_path = cand
        if os.path.exists(cascade_path):
            clf = cv2.CascadeClassifier(cascade_path)
            _cascades[name] = clf if not clf.empty() else None
        else:
            _cascades[name] = None
    return _cascades.get(name)


def get_yunet_detector(input_size=(320, 320)):
    """Loads and caches the official OpenCV YuNet DNN face detector."""
    global _yunet_detector
    yunet_path = os.path.join(CASCADES_DIR, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(yunet_path) or not hasattr(cv2, "FaceDetectorYN"):
        return None
    try:
        if _yunet_detector is None:
            _yunet_detector = cv2.FaceDetectorYN.create(
                model=yunet_path,
                config="",
                input_size=input_size,
                score_threshold=0.55,
                nms_threshold=0.3,
                top_k=5000
            )
        else:
            _yunet_detector.setInputSize(input_size)
        return _yunet_detector
    except Exception as e:
        print(f"[WARN] Failed to initialize YuNet detector: {e}")
        return None


def detect_faces_yunet(bgr_image):
    """Detects faces using OpenCV YuNet DNN detector. Returns list of (x, y, w, h)."""
    if bgr_image is None or bgr_image.size == 0:
        return []
    h, w = bgr_image.shape[:2]
    detector = get_yunet_detector(input_size=(w, h))
    if detector is None:
        return []
    try:
        detector.setInputSize((w, h))
        _, faces = detector.detect(bgr_image)
        if faces is None or len(faces) == 0:
            return []
        boxes = []
        for face in faces:
            score = float(face[14])
            if score < 0.50:
                continue
            x, y, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
            # Clamp inside image
            x = max(0, x)
            y = max(0, y)
            fw = max(10, min(w - x, fw))
            fh = max(10, min(h - y, fh))
            boxes.append((x, y, fw, fh))
        return boxes
    except Exception as e:
        print(f"[WARN] YuNet detection error: {e}")
        return []


def detect_faces_haar(bgr_image, min_size=(40, 40)):
    """Multi-pass Haar cascade face detector with CLAHE, equalization, and downscale normalization."""
    if bgr_image is None or bgr_image.size == 0:
        return []
    orig_h, orig_w = bgr_image.shape[:2]

    # Normalize image scale if too large for Haar performance/accuracy
    scale = 1.0
    max_dim = max(orig_h, orig_w)
    if max_dim > 800:
        scale = 800.0 / max_dim
        proc_img = cv2.resize(bgr_image, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        proc_img = bgr_image

    proc_h, proc_w = proc_img.shape[:2]
    gray = cv2.cvtColor(proc_img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_gray = clahe.apply(gray)
    eq_gray = cv2.equalizeHist(gray)

    cascade_names = [
        "haarcascade_frontalface_alt2",
        "haarcascade_frontalface_default",
        "haarcascade_frontalface_alt",
        "haarcascade_profileface"
    ]
    cascades = [get_cascade(name) for name in cascade_names]
    cascades = [c for c in cascades if c is not None and not c.empty()]

    scaled_min_size = (max(24, int(min_size[0] * scale)), max(24, int(min_size[1] * scale)))

    # Primary pass: Alt2, Default, Alt across CLAHE, raw Gray, Equalized
    for c in cascades:
        for img_variant in (clahe_gray, gray, eq_gray):
            faces = c.detectMultiScale(
                img_variant,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=scaled_min_size,
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            if len(faces) > 0:
                unscaled_faces = []
                for (x, y, w, h) in faces:
                    ux = int(round(x / scale))
                    uy = int(round(y / scale))
                    uw = int(round(w / scale))
                    uh = int(round(h / scale))
                    unscaled_faces.append((ux, uy, uw, uh))
                return unscaled_faces

    # Flipped profile pass (for other profile angle)
    prof_c = get_cascade("haarcascade_profileface")
    if prof_c is not None and not prof_c.empty():
        flipped_gray = cv2.flip(clahe_gray, 1)
        faces = prof_c.detectMultiScale(
            flipped_gray,
            scaleFactor=1.12,
            minNeighbors=4,
            minSize=scaled_min_size
        )
        if len(faces) > 0:
            unscaled = []
            for (x, y, w, h) in faces:
                real_x = proc_w - x - w
                unscaled.append((int(round(real_x / scale)), int(round(y / scale)), int(round(w / scale)), int(round(h / scale))))
            return unscaled

    # Secondary relaxed pass with smaller min_size
    fallback_min_size = (max(20, scaled_min_size[0] // 2), max(20, scaled_min_size[1] // 2))
    for c in cascades[:2]:
        for img_variant in (clahe_gray, gray):
            faces = c.detectMultiScale(
                img_variant,
                scaleFactor=1.15,
                minNeighbors=3,
                minSize=fallback_min_size,
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            if len(faces) > 0:
                return [(int(round(x / scale)), int(round(y / scale)), int(round(w / scale)), int(round(h / scale))) for (x, y, w, h) in faces]

    return []


def detect_faces(bgr_image, min_size=(40, 40)):
    """
    State-of-the-art multi-detector pipeline:
    1. YuNet Deep Neural Network face detector (fast, angle/illumination invariant)
    2. Robust multi-pass Haar cascades fallback (Alt2, Default, Alt, Profile, Equalized)
    Returns list of (x, y, w, h) bounding boxes.
    """
    if bgr_image is None or bgr_image.size == 0:
        return []

    # 1. Try YuNet DNN Detector first
    yunet_faces = detect_faces_yunet(bgr_image)
    if yunet_faces:
        return yunet_faces

    # 2. Fall back to multi-pass Haar cascades
    haar_faces = detect_faces_haar(bgr_image, min_size=min_size)
    if haar_faces:
        return haar_faces

    return []


def extract_primary_face(bgr_image, target_size=(200, 200), fallback_to_center=True, margin_ratio=0.08):
    """
    Finds largest face in the image, crops with a comfortable padding margin,
    converts to grayscale, applies histogram equalization, and returns (cropped_gray, (x, y, w, h)).
    """
    if bgr_image is None or bgr_image.size == 0:
        return None, None

    img_h, img_w = bgr_image.shape[:2]
    faces = detect_faces(bgr_image)

    if not faces:
        if not fallback_to_center:
            return None, None
        cw, ch = int(img_w * 0.6), int(img_h * 0.6)
        cx, cy = int((img_w - cw) / 2), int((img_h - ch) / 2)
        x, y, w, h = cx, cy, cw, ch
    else:
        largest = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest

    # Add margin padding around face box
    pad_x = int(w * margin_ratio)
    pad_y = int(h * margin_ratio)
    crop_x1 = max(0, x - pad_x)
    crop_y1 = max(0, y - pad_y)
    crop_x2 = min(img_w, x + w + pad_x)
    crop_y2 = min(img_h, y + h + pad_y)

    face_roi = bgr_image[crop_y1:crop_y2, crop_x1:crop_x2]
    if face_roi.size == 0:
        return None, None

    gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    gray_face = cv2.equalizeHist(gray_face)
    if target_size:
        gray_face = cv2.resize(gray_face, target_size, interpolation=cv2.INTER_AREA)

    return gray_face, (int(x), int(y), int(w), int(h))


def save_user_face_sample(user_id, bgr_image, faces_dir, allow_fallback=False):
    """
    Crops primary face and saves it into faces_dir as user_{user_id}_{counter}.jpg.
    Also produces multi-variation training samples (mirrored, contrast-enhanced)
    to dramatically boost LBPH biometric accuracy.
    Returns primary saved file path, or None if no face detected and allow_fallback is False.
    """
    os.makedirs(faces_dir, exist_ok=True)
    gray_face, bbox = extract_primary_face(bgr_image, fallback_to_center=allow_fallback)
    if gray_face is None:
        return None

    # Count existing user primary samples
    existing = [f for f in os.listdir(faces_dir) if f.startswith(f"user_{user_id}_") and not ("_var" in f or "_flip" in f)]
    idx = len(existing) + 1

    primary_filename = f"user_{user_id}_{idx}.jpg"
    primary_path = os.path.join(faces_dir, primary_filename)
    cv2.imwrite(primary_path, gray_face)

    # Augmented variation 1: Horizontally flipped
    flip_path = os.path.join(faces_dir, f"user_{user_id}_{idx}_flip.jpg")
    cv2.imwrite(flip_path, cv2.flip(gray_face, 1))

    # Augmented variation 2: CLAHE enhanced
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    clahe_face = clahe.apply(gray_face)
    cv2.imwrite(os.path.join(faces_dir, f"user_{user_id}_{idx}_var1.jpg"), clahe_face)

    # Augmented variation 3: Slight gamma brightness boost
    gamma_boost = np.clip(np.power(gray_face / 255.0, 0.85) * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(faces_dir, f"user_{user_id}_{idx}_var2.jpg"), gamma_boost)

    return primary_path


def train_recognizer(faces_dir, model_save_path):
    """
    Reads all user face crops in faces_dir, trains LBPHFaceRecognizer,
    and saves model to model_save_path. Returns number of training samples used.
    """
    if not os.path.exists(faces_dir):
        return 0

    face_samples = []
    user_ids = []

    for filename in os.listdir(faces_dir):
        if not (filename.startswith("user_") and filename.endswith(".jpg")):
            continue
        try:
            parts = filename.split("_")
            uid = int(parts[1])
            img_path = os.path.join(faces_dir, filename)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                gray = cv2.resize(gray, (200, 200))
                face_samples.append(gray)
                user_ids.append(uid)
        except (ValueError, IndexError):
            continue

    if not face_samples:
        return 0

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(face_samples, np.array(user_ids, dtype=np.int32))
    os.makedirs(os.path.dirname(os.path.abspath(model_save_path)), exist_ok=True)
    recognizer.save(model_save_path)
    return len(face_samples)


def recognize_face(bgr_image, model_path, distance_threshold=82.0):
    """
    Attempts to match the face in bgr_image against the trained LBPH model.
    Returns dict:
      {
         'face_detected': bool,
         'matched': bool,
         'user_id': int or None,
         'confidence_pct': float (0-100),
         'raw_distance': float,
         'bbox': (x, y, w, h)
      }
    """
    res = {
        "face_detected": False,
        "matched": False,
        "user_id": None,
        "confidence_pct": 0.0,
        "raw_distance": 999.0,
        "bbox": None
    }

    if not os.path.exists(model_path):
        return res

    faces = detect_faces(bgr_image)
    if not faces:
        return res

    res["face_detected"] = True
    gray_face, bbox = extract_primary_face(bgr_image, fallback_to_center=False)
    if gray_face is None:
        return res

    res["bbox"] = bbox

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(model_path)
        pred_user_id, distance = recognizer.predict(gray_face)
        res["raw_distance"] = round(float(distance), 2)

        # In LBPH, lower distance means closer match. Typical match distance is < 70-85.
        if distance <= distance_threshold:
            res["matched"] = True
            res["user_id"] = int(pred_user_id)
            conf = max(50.0, min(99.0, 100.0 - (distance / distance_threshold) * 45.0))
            res["confidence_pct"] = round(conf, 1)
        else:
            res["matched"] = False
            res["confidence_pct"] = round(max(5.0, 100.0 - (distance / 120.0) * 100.0), 1)
    except Exception as e:
        print(f"[ERROR] Recognition error: {e}")

    return res
