# ─────────────────────────────────────────────────────────────────────
# CAMERA MODULE — Live Document Scanner + KYC Face Match
# Uses your laptop's webcam via OpenCV
# ─────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
from PIL import Image
import io
import os


# ── PART 1: DOCUMENT BOUNDARY DETECTION ─────────────────────────────

def detect_document_boundary(img_array):
    """
    Detects the edges of a document in a camera frame.
    Draws a green border around the detected document.
    Returns the annotated image + whether a document was found.
    """
    annotated = img_array.copy()
    h, w = img_array.shape[:2]

    # Convert to grayscale and blur
    gray    = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Dilate edges to connect broken lines
    kernel = np.ones((3, 3), np.uint8)
    edges  = cv2.dilate(edges, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return annotated, False, None

    # Find the largest rectangular contour (likely the document)
    best_contour  = None
    best_area     = 0
    doc_corners   = None
    min_area      = (h * w) * 0.15   # Must be at least 15% of frame

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        # Approximate the contour to a polygon
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        # We want a quadrilateral (4 corners = document)
        if len(approx) == 4 and area > best_area:
            best_area    = area
            best_contour = approx
            doc_corners  = approx

    if best_contour is not None:
        # Draw green border around document
        cv2.drawContours(annotated, [best_contour], -1, (0, 255, 80), 3)

        # Draw corner dots
        for point in best_contour:
            x, y = point[0]
            cv2.circle(annotated, (x, y), 8, (0, 255, 80), -1)

        # Label
        cv2.putText(annotated, "DOCUMENT DETECTED",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 80), 2)
        return annotated, True, doc_corners

    # No rectangle found — show scanning message
    cv2.putText(annotated, "Align document in frame...",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 200, 255), 2)
    return annotated, False, None


def crop_and_straighten_document(img_array, corners):
    """
    Given the 4 corner points of a document,
    perspective-transforms it to a flat, straightened image.
    """
    if corners is None:
        return img_array

    pts = corners.reshape(4, 2).astype(np.float32)

    # Sort corners: top-left, top-right, bottom-right, bottom-left
    rect  = _order_points(pts)
    (tl, tr, br, bl) = rect

    # Compute output dimensions
    widthA  = np.linalg.norm(br - bl)
    widthB  = np.linalg.norm(tr - tl)
    maxW    = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxH    = max(int(heightA), int(heightB))

    # Destination points for the bird-eye view
    dst = np.array([
        [0,        0       ],
        [maxW - 1, 0       ],
        [maxW - 1, maxH - 1],
        [0,        maxH - 1],
    ], dtype=np.float32)

    # Apply perspective transform
    M       = cv2.getPerspectiveTransform(rect, dst)
    warped  = cv2.warpPerspective(img_array, M, (maxW, maxH))
    return warped


def _order_points(pts):
    """Sorts 4 points into top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s    = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]     # Top-left
    rect[2] = pts[np.argmax(s)]     # Bottom-right
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = pts[np.argmax(diff)]  # Bottom-left
    return rect


# ── PART 2: FACE DETECTION ───────────────────────────────────────────

def _get_face_cascade():
    """Loads OpenCV's built-in face detector — no download needed."""
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    return cv2.CascadeClassifier(cascade_path)


def detect_faces(img_array):
    """
    Detects all faces in an image.
    Returns list of (x, y, w, h) bounding boxes.
    """
    face_cascade = _get_face_cascade()
    gray         = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    faces        = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )
    return faces if len(faces) > 0 else []


def extract_face_from_document(img_array):
    """
    Finds the face photo on an ID document.
    Returns the cropped face image, or None if not found.
    """
    faces = detect_faces(img_array)

    if len(faces) == 0:
        return None, None, "No face detected on document"

    # Take the largest face (most likely the ID photo)
    largest = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = largest

    # Add padding around face
    pad = int(w * 0.2)
    x1  = max(0, x - pad)
    y1  = max(0, y - pad)
    x2  = min(img_array.shape[1], x + w + pad)
    y2  = min(img_array.shape[0], y + h + pad)

    face_crop = img_array[y1:y2, x1:x2]

    # Annotate original image
    annotated = img_array.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 255), 3)
    cv2.putText(annotated, "ID Photo Found",
                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 200, 255), 2)

    return face_crop, annotated, "Face found on document"


def extract_face_from_selfie(img_array):
    """
    Detects the face in a live selfie photo.
    Returns cropped face + annotated image.
    """
    faces = detect_faces(img_array)

    if len(faces) == 0:
        return None, img_array, "No face detected in selfie — try better lighting"

    x, y, w, h = faces[0]   # Take first (closest) face

    pad = int(w * 0.25)
    x1  = max(0, x - pad)
    y1  = max(0, y - pad)
    x2  = min(img_array.shape[1], x + w + pad)
    y2  = min(img_array.shape[0], y + h + pad)

    face_crop = img_array[y1:y2, x1:x2]

    annotated = img_array.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (80, 255, 80), 3)
    cv2.putText(annotated, "Face Detected",
                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (80, 255, 80), 2)

    return face_crop, annotated, "Face detected in selfie"


# ── PART 3: FACE MATCHING ─────────────────────────────────────────────

def match_faces(face1, face2):
    """
    Compares two face images and returns a similarity score.
    Uses ORB feature matching — works with OpenCV only, no extra libs needed.

    Returns:
        match_score  : 0–100 (higher = more similar)
        verdict      : MATCH / POSSIBLE MATCH / NO MATCH
        color        : hex color for display
        details      : explanation string
    """
    if face1 is None or face2 is None:
        return 0, "NO MATCH", "#E74C3C", "One or both faces not detected"

    # Resize both to same size for fair comparison
    size = (128, 128)
    f1   = cv2.resize(face1, size)
    f2   = cv2.resize(face2, size)

    # Convert to grayscale
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)

    # ── Method 1: Histogram comparison ───────────────────────────────
    hist1     = cv2.calcHist([g1], [0], None, [256], [0, 256])
    hist2     = cv2.calcHist([g2], [0], None, [256], [0, 256])
    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)
    hist_score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    hist_pct   = max(0, hist_score * 100)

    # ── Method 2: ORB Feature Matching ───────────────────────────────
    orb        = cv2.ORB_create(nfeatures=500)
    kp1, des1  = orb.detectAndCompute(g1, None)
    kp2, des2  = orb.detectAndCompute(g2, None)

    orb_pct = 0
    if des1 is not None and des2 is not None and len(des1) > 5 and len(des2) > 5:
        bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        # Good matches = distance < 50
        good_matches = [m for m in matches if m.distance < 50]
        if len(matches) > 0:
            orb_pct = (len(good_matches) / min(len(kp1), len(kp2))) * 100
            orb_pct = min(orb_pct * 3, 100)   # Scale up

    # ── Method 3: Structural Similarity (SSIM-like) ──────────────────
    diff      = cv2.absdiff(g1, g2)
    ssim_pct  = max(0, (1 - np.mean(diff) / 128) * 100)

    # Weighted final score
    final_score = (hist_pct * 0.35) + (orb_pct * 0.40) + (ssim_pct * 0.25)
    final_score = round(min(final_score, 100), 1)

    # Verdict
    if final_score >= 55:
        verdict = "✅ MATCH"
        color   = "#27AE60"
        details = f"Faces appear to belong to the same person (Score: {final_score:.1f}/100)"
    elif final_score >= 35:
        verdict = "⚠️ POSSIBLE MATCH"
        color   = "#E67E22"
        details = f"Partial similarity detected — manual review recommended (Score: {final_score:.1f}/100)"
    else:
        verdict = "❌ NO MATCH"
        color   = "#E74C3C"
        details = f"Faces do not appear to match (Score: {final_score:.1f}/100)"

    return final_score, verdict, color, details


# ── HELPERS ──────────────────────────────────────────────────────────

def pil_to_cv2(pil_img):
    """Converts PIL Image → OpenCV BGR array."""
    rgb = np.array(pil_img.convert('RGB'))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cv2_to_bytes(img_array):
    """Converts OpenCV array → PNG bytes for Streamlit."""
    _, buffer = cv2.imencode('.png', img_array)
    return buffer.tobytes()


def bytes_to_cv2(img_bytes):
    """Converts raw bytes → OpenCV array."""
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def streamlit_img_to_cv2(st_image):
    """Converts Streamlit camera_input image → OpenCV array."""
    if st_image is None:
        return None
    pil_img = Image.open(st_image)
    return pil_to_cv2(pil_img)