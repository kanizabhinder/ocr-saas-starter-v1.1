import io
from typing import Optional, List, Tuple
from PIL import Image, ImageOps
import pytesseract

# OpenCV for better pre-processing
import cv2
import numpy as np

def allowed_image(content_type: Optional[str]) -> bool:
    if not content_type:
        return False
    return content_type.lower() in ("image/png", "image/jpeg", "image/jpg")

def _to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def _from_cv(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def _variants(img_bgr: np.ndarray) -> List[np.ndarray]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = 1.0
    if max(h, w) < 1000:
        scale = 2.0
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    med = cv2.medianBlur(gray, 3)
    bil = cv2.bilateralFilter(gray, 9, 75, 75)
    thr_otsu = cv2.threshold(med, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    thr_inv = cv2.bitwise_not(thr_otsu)
    thr_adapt = cv2.adaptiveThreshold(
        bil, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
    kernel = np.ones((2, 2), np.uint8)
    open1 = cv2.morphologyEx(thr_adapt, cv2.MORPH_OPEN, kernel, iterations=1)
    close1 = cv2.morphologyEx(thr_adapt, cv2.MORPH_CLOSE, kernel, iterations=1)
    gauss = cv2.GaussianBlur(gray, (0, 0), 3)
    unsharp = cv2.addWeighted(gray, 1.5, gauss, -0.5, 0)
    return [
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(thr_otsu, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(thr_inv, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(thr_adapt, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(open1, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(close1, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(unsharp, cv2.COLOR_GRAY2BGR),
    ]

def _ocr_with_conf(pil_img: Image.Image, lang: str = "eng") -> Tuple[str, float]:
    config = "--oem 3 --psm 6"
    try:
        data = pytesseract.image_to_data(pil_img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
        texts = []
        confs = []
        for t, c in zip(data.get("text", []), data.get("conf", [])):
            try:
                c = float(c)
            except:
                c = -1.0
            if t and c >= 0:
                texts.append(t)
                confs.append(c)
        text_joined = " ".join(texts).strip()
        mean_conf = float(np.mean(confs)) if confs else -1.0
        plain = pytesseract.image_to_string(pil_img, lang=lang, config=config).strip()
        text_out = plain if len(plain) > len(text_joined) else text_joined
        return text_out, mean_conf
    except Exception:
        try:
            plain = pytesseract.image_to_string(pil_img, lang=lang).strip()
            return plain, -1.0
        except Exception:
            return "", -1.0

def ocr_image(image_bytes: bytes, lang: str = "eng") -> str:
    pil = Image.open(io.BytesIO(image_bytes))
    pil = ImageOps.exif_transpose(pil)
    try:
        bgr = _to_cv(pil)
        variants = _variants(bgr)
        best_text, best_conf = "", -1.0
        for cv_img in variants:
            cand_pil = _from_cv(cv_img)
            text, conf = _ocr_with_conf(cand_pil, lang=lang)
            if conf > best_conf or (conf == best_conf and len(text) > len(best_text)):
                best_text, best_conf = text, conf
        if not best_text:
            best_text = pytesseract.image_to_string(pil, lang=lang).strip()
        return best_text
    except Exception:
        try:
            return pytesseract.image_to_string(pil, lang=lang).strip()
        except Exception:
            return ""
