from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import cv2
import numpy as np
import requests
import os
import uuid
from supabase import create_client

app = FastAPI()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_ROLE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
CROP_BUCKET = os.environ.get("CROP_BUCKET", "embryo-crops")

supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

class SplitRequest(BaseModel):
    case_id: str
    source_image_url: str
    source_storage_path: str | None = None
    max_embryos: int = 5

def crop_with_margin(img, x, y, w, h, margin_ratio=0.18):
    margin_x = int(w * margin_ratio)
    margin_y = int(h * margin_ratio)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(img.shape[1], x + w + margin_x)
    y2 = min(img.shape[0], y + h + margin_y)

    return img[y1:y2, x1:x2], {
        "x": int(x1),
        "y": int(y1),
        "w": int(x2 - x1),
        "h": int(y2 - y1),
    }

def detect_embryos(img, max_embryos=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=80,
        param1=80,
        param2=28,
        minRadius=35,
        maxRadius=220,
    )

    results = []
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (cx, cy, r) in circles:
            x = max(0, cx - r)
            y = max(0, cy - r)
            w = min(img.shape[1] - x, 2 * r)
            h = min(img.shape[0] - y, 2 * r)
            results.append((x, y, w, h))

    # Fallback contour detection if circles not found
    if not results:
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 31, 4
        )
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 3000:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(h)
            if aspect < 0.7 or aspect > 1.3:
                continue

            peri = cv2.arcLength(cnt, True)
            if peri == 0:
                continue
            circularity = 4 * np.pi * area / (peri * peri)
            if circularity < 0.45:
                continue

            results.append((x, y, w, h))

    # Sort left-to-right, then top-to-bottom
    results = sorted(results, key=lambda b: (b[1] // 50, b[0]))
    return results[:max_embryos]

@app.post("/split")
def split_embryos(req: SplitRequest):
    resp = requests.get(req.source_image_url, timeout=30)
    if resp.status_code != 200:
        raise HTTPException(status_code=400, detail="Could not fetch source image")

    nparr = np.frombuffer(resp.content, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image data")

    boxes = detect_embryos(img, req.max_embryos)
    if not boxes:
        raise HTTPException(status_code=400, detail="No embryos detected")

    crops = []

    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        crop_img, bbox = crop_with_margin(img, x, y, w, h)

        # standard thumbnail size
        thumb = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_AREA)

        ok, encoded = cv2.imencode(".png", thumb)
        if not ok:
            continue

        storage_path = f"{req.case_id}/embryo_{idx}.png"
        upload_res = supabase.storage.from_(CROP_BUCKET).upload(
            storage_path,
            encoded.tobytes(),
            {"content-type": "image/png", "upsert": True},
        )

        # public url or signed url approach
        public_url = supabase.storage.from_(CROP_BUCKET).get_public_url(storage_path)

        crops.append({
            "image_seq": idx,
            "image_auto_id": f"{req.case_id}-IMG{idx}",
            "crop_url": public_url,
            "crop_storage_path": storage_path,
            "bbox_json": bbox,
        })

    return {
        "case_id": req.case_id,
        "count": len(crops),
        "crops": crops,
    }
