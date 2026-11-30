"""Image quality gate + optional OCR (pytesseract). Works without Tesseract: returns quality report and asks for pasted text."""
import io
import numpy as np
try:
    import cv2
except ImportError: cv2 = None

def quality(data: bytes) -> dict:
    if cv2 is None: return dict(ok=True, label="Unchecked", reasons=["OpenCV not installed"], recommendation="")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None: return dict(ok=False, label="Invalid", reasons=["File is not a readable image"], recommendation="Upload a JPG or PNG photo.")
    h, w = img.shape; blur = float(cv2.Laplacian(img, cv2.CV_64F).var()); bright = float(img.mean()); reasons = []
    if min(h, w) < 600: reasons.append(f"Low resolution ({w}x{h})")
    if blur < 60: reasons.append("Image looks blurry")
    if bright < 60: reasons.append("Image is too dark")
    if bright > 215: reasons.append("Image is overexposed")
    label = "Good" if not reasons else "Poor" if len(reasons) > 1 else "Fair"
    return dict(ok=label != "Poor", label=label, reasons=reasons or ["Resolution, sharpness and brightness look acceptable"], metrics=dict(width=w, height=h, sharpness=round(blur, 1), brightness=round(bright, 1)),
                recommendation="" if label == "Good" else "Upload a clearer, well-lit, high-resolution image.")

def ocr_text(data: bytes) -> dict:
    try:
        import pytesseract; from PIL import Image
        img = Image.open(io.BytesIO(data)); d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        confs = [float(c) for c in d["conf"] if str(c) not in ("-1",) and float(c) >= 0]
        return dict(available=True, text=pytesseract.image_to_string(img), confidence=round(sum(confs) / len(confs) / 100, 2) if confs else 0.0)
    except Exception as e:
        return dict(available=False, text="", confidence=0.0, error="OCR engine unavailable (install Tesseract + pytesseract). Paste the prescription text instead.")
