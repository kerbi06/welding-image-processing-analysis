#!/usr/bin/env python3
from pathlib import Path
import math
import cv2
import numpy as np

# ====== CONFIG ======
IN_ROOT = Path("weld_zoom_labeled")   # cambia a "weld_zoom" si quieres sin etiquetas
OUT_DIR = Path("contact_sheets")

COLS = 10            # columnas
THUMB_W = 220        # ancho miniatura (px)
MARGIN = 8           # margen (px)
MAX_FRAMES = None    # None = todos, o ej 80

# ====================
def ensure_bgr(img):
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def make_sheet(images, cols, thumb_w, margin):
    images = [ensure_bgr(im) for im in images if im is not None]
    images = [im for im in images if im is not None]
    if not images:
        return None

    h0, w0 = images[0].shape[:2]
    thumb_h = int(round(h0 * (thumb_w / w0)))
    thumb_h = max(1, thumb_h)

    n = len(images)
    rows = math.ceil(n / cols)

    sheet_w = cols * thumb_w + (cols + 1) * margin
    sheet_h = rows * thumb_h + (rows + 1) * margin

    sheet = np.zeros((sheet_h, sheet_w, 3), dtype=np.uint8)

    for i, img in enumerate(images):
        r = i // cols
        c = i % cols
        x = margin + c * (thumb_w + margin)
        y = margin + r * (thumb_h + margin)

        thumb = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

        if y + thumb_h > sheet_h or x + thumb_w > sheet_w:
            continue

        sheet[y:y+thumb_h, x:x+thumb_w] = thumb

    return sheet

def main():
    if not IN_ROOT.exists():
        print(f"No existe {IN_ROOT}/")
        return
    OUT_DIR.mkdir(exist_ok=True)

    exp_dirs = sorted([p for p in IN_ROOT.iterdir() if p.is_dir()])
    if not exp_dirs:
        print(f"No hay carpetas dentro de {IN_ROOT}/")
        return

    for exp_dir in exp_dirs:
        exp = exp_dir.name
        frames = sorted(exp_dir.glob("*.png"))
        if not frames:
            print(f"{exp}: no PNGs")
            continue

        if MAX_FRAMES is not None:
            frames = frames[:MAX_FRAMES]

        imgs = []
        for fp in frames:
            img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            imgs.append(img)

        sheet = make_sheet(imgs, COLS, THUMB_W, MARGIN)
        if sheet is None:
            print(f"{exp}: no pude armar hoja")
            continue

        out_path = OUT_DIR / f"{exp}.png"
        cv2.imwrite(str(out_path), sheet)
        print(f"✅ {exp}: hoja creada -> {out_path}")

    print("\n Listo: contact_sheets/<Exp>.png")

if __name__ == "__main__":
    main()
