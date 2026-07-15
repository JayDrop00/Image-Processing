import os
import cv2
import base64
import numpy as np
import pickle
from config import UPLOAD_DIR, THRESHOLD

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ENCODINGS_FILE = os.path.join(DATA_DIR, "face_encodings.pkl")

_face_cascade = None


def _get_cascade():
    global _face_cascade
    if _face_cascade is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(cascade_path)
    return _face_cascade


def _preprocess_face(face_img, size=(100, 100)):
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
    resized = cv2.resize(gray, size)
    normalized = cv2.equalizeHist(resized)
    return normalized


def _detect_face(image):
    cascade = _get_cascade()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return image[y:y+h, x:x+w]


def _load_encodings():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, "rb") as f:
            return pickle.load(f)
    return {"users": {}}


def _save_encodings(data):
    os.makedirs(os.path.dirname(ENCODINGS_FILE), exist_ok=True)
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)


def _compute_lbp(gray_img):
    rows, cols = gray_img.shape
    lbp = np.zeros_like(gray_img)
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            center = gray_img[i, j]
            code = 0
            code |= (1 << 7) if gray_img[i-1, j-1] >= center else 0
            code |= (1 << 6) if gray_img[i-1, j] >= center else 0
            code |= (1 << 5) if gray_img[i-1, j+1] >= center else 0
            code |= (1 << 4) if gray_img[i, j+1] >= center else 0
            code |= (1 << 3) if gray_img[i+1, j+1] >= center else 0
            code |= (1 << 2) if gray_img[i+1, j] >= center else 0
            code |= (1 << 1) if gray_img[i+1, j-1] >= center else 0
            code |= (1 << 0) if gray_img[i, j-1] >= center else 0
            lbp[i, j] = code
    return lbp


def _compute_histogram(lbp_img, num_regions=4, num_bins=16):
    h, w = lbp_img.shape
    region_h = h // num_regions
    region_w = w // num_regions
    hist = []
    for i in range(num_regions):
        for j in range(num_regions):
            region = lbp_img[i*region_h:(i+1)*region_h, j*region_w:(j+1)*region_w]
            region_hist, _ = np.histogram(region, bins=num_bins, range=(0, 256))
            region_hist = region_hist.astype(float)
            region_hist /= (region_hist.sum() + 1e-6)
            hist.extend(region_hist)
    return np.array(hist)


def encode_face_from_path(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    return _extract_encoding(image)


def encode_face_from_base64(base64_string):
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
    try:
        img_data = base64.b64decode(base64_string)
        nparr = np.frombuffer(img_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return None
        return _extract_encoding(image)
    except Exception as e:
        print(f"Error decoding base64: {e}")
        return None


def _extract_encoding(image):
    face = _detect_face(image)
    if face is None:
        return None
    processed = _preprocess_face(face)
    lbp = _compute_lbp(processed)
    encoding = _compute_histogram(lbp)
    return encoding.tolist()


def cosine_distance(a, b):
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - np.dot(a, b) / (norm_a * norm_b)


def find_match(captured_encoding, users):
    if captured_encoding is None:
        return None, None, None

    best_match = None
    best_distance = float("inf")

    for user in users:
        for pose in user["poses"]:
            stored_encoding_str = pose["face_encoding"]
            if not stored_encoding_str:
                continue
            try:
                stored_encoding = [float(x) for x in stored_encoding_str.split(",")]
            except (ValueError, TypeError):
                continue

            distance = cosine_distance(captured_encoding, stored_encoding)

            if distance < THRESHOLD and distance < best_distance:
                best_distance = distance
                best_match = user

    if best_match:
        confidence = round((1.0 - best_distance) * 100, 1)
        return best_match, best_distance, confidence
    return None, None, None
