import cv2
import numpy as np
from pathlib import Path

input_dir = Path("output/Exp3")
output_dir = Path("comparison")
output_dir.mkdir(parents=True, exist_ok=True)

valid_exts = {".png", ".jpg", ".jpeg"}

image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_exts]

print(f"Procesando {len(image_files)} imágenes...")

for img_path in sorted(image_files):
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"Error leyendo: {img_path.name}")
        continue

    original = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = original.copy()

    blur = cv2.GaussianBlur(gray, (15, 15), 0)

    min_val = np.min(gray)
    max_val = np.max(gray)

    if max_val - min_val == 0:
        continue

    intensity = ((gray - min_val) / (max_val - min_val) * 255).astype('uint8')

    negative_blur = 255 - blur

    _, thresh = cv2.threshold(negative_blur, 80, 255, cv2.THRESH_BINARY_INV)

    images = [original, gray, blur, intensity, negative_blur, thresh]
    images_bgr = [cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) for im in images]

    height = 300
    resized = [cv2.resize(im, (int(im.shape[1]*height/im.shape[0]), height)) for im in images_bgr]

    comparison = cv2.hconcat(resized)

    out_path = output_dir / f"{img_path.stem}_comparison.png"
    cv2.imwrite(str(out_path), comparison)

    print(f"Guardado: {out_path.name}")

print("Proceso terminado.")